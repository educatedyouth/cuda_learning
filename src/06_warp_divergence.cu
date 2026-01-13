#include "cuda_runtime.h"
#include <stdio.h>
#include <cmath>
#include "../include/cuda_utils.h"
#include "device_launch_parameters.h"
// 为了让 Nsight Compute 能明显测出差别，我们需要一定的计算量
// 这里的 math_op 只是为了消耗时钟周期
__device__ float math_op(float a, float b) {
    float val = a;
    for (int i = 0; i < 100; i++) {
        val = val * b + a;
    }
    return val;
}

// 【Kernel 1】高分歧版本 (High Divergence)
// if (tid % 2) -> 导致 Warp 内部相邻线程进入不同分支
__global__ void mathKernelDivergence(float* c) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 1.0f;
    float b = 2.0f;

    // 奇数线程走 else，偶数线程走 if
    // 同一个 32 线程的 Warp 里，既有奇数又有偶数
    if (tid % 2 == 0) {
        c[tid] = math_op(a, b);
    }
    else {
        c[tid] = math_op(b, a);
    }
}

// 【Kernel 2】无分歧版本 (No Divergence / Aligned)
// if ((tid / 32) % 2) -> 按照 Warp ID 来分支
// Warp 0 (Threads 0-31) 算出来全是 0 -> 也就是全走 if
// Warp 1 (Threads 32-63) 算出来全是 1 -> 也就是全走 else
__global__ void mathKernelNoDivergence(float* c) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 1.0f;
    float b = 2.0f;

    // 整个 Warp 走同一条路
    if ((tid / 32) % 2 == 0) {
        c[tid] = math_op(a, b);
    }
    else {
        c[tid] = math_op(b, a);
    }
}

void warpDivergenceDemo() {
    printf("\n[Warp Divergence] Starting...\n");
    int size = 1024 * 1024; // 1M 元素
    int bytes = size * sizeof(float);

    float* d_c;
    CHECK(cudaMalloc((void**)&d_c, bytes));

    dim3 block(128);
    dim3 grid(size / block.x);

    printf("Running Divergent Kernel...\n");
    mathKernelDivergence << <grid, block >> > (d_c);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    printf("Running Aligned Kernel...\n");
    mathKernelNoDivergence << <grid, block >> > (d_c);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    printf("Done. Please use Nsight Compute to profile this.\n");
    CHECK(cudaFree(d_c));
}