#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include <cmath>
#include "../include/cuda_utils.h"
#include "../include/15_stream_order.h"
#include "device_launch_parameters.h"
#define N (1024 * 1024 * 10) // 10M float (40MB)
#define N_STREAMS 4          // 4 个流
#define CHUNK_SIZE (N / N_STREAMS)

// Kernel A: 模拟轻量级预处理 (比如归一化)
__global__ void preprocessKernel(const float* in, float* temp, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // 简单的线性操作
        temp[idx] = in[idx] * 0.5f + 10.0f;
    }
}

// Kernel B: 模拟重量级计算 (比如矩阵运算或复杂公式)
__global__ void processKernel(const float* temp, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = temp[idx];
        // 暴力循环增加计算密度
        for (int i = 0; i < 200; ++i) {
            val = sinf(val) * cosf(val) + sqrtf(fabsf(val));
        }
        out[idx] = val;
    }
}

// =========================================================
// 模式 1: 广度优先 (The Trap)
// 这种写法符合 CPU 直觉，但在 GPU 流水线上往往是灾难
// =========================================================
void runBreadthFirst(float* h_in, float* h_out, float* d_in, float* d_temp, float* d_out, cudaStream_t* streams) {
    printf(">> Mode 1: Breadth-First (Batched Submission)...\n");

    // 阶段 1: 一口气发射所有流的 H2D
    for (int i = 0; i < N_STREAMS; ++i) {
        int offset = i * CHUNK_SIZE;
        CHECK(cudaMemcpyAsync(&d_in[offset], &h_in[offset],
            CHUNK_SIZE * sizeof(float), cudaMemcpyHostToDevice, streams[i]));
    }

    // 阶段 2: 一口气发射所有流的 Kernel A
    for (int i = 0; i < N_STREAMS; ++i) {
        int offset = i * CHUNK_SIZE;
        preprocessKernel << <CHUNK_SIZE / 256, 256, 0, streams[i] >> > (&d_in[offset], &d_temp[offset], CHUNK_SIZE);
    }

    // 阶段 3: 一口气发射所有流的 Kernel B
    for (int i = 0; i < N_STREAMS; ++i) {
        int offset = i * CHUNK_SIZE;
        processKernel << <CHUNK_SIZE / 256, 256, 0, streams[i] >> > (&d_temp[offset], &d_out[offset], CHUNK_SIZE);
    }

    // 阶段 4: 一口气发射所有流的 D2H
    for (int i = 0; i < N_STREAMS; ++i) {
        int offset = i * CHUNK_SIZE;
        CHECK(cudaMemcpyAsync(&h_out[offset], &d_out[offset],
            CHUNK_SIZE * sizeof(float), cudaMemcpyDeviceToHost, streams[i]));
    }
}

// =========================================================
// 模式 2: 深度优先 (The Best Practice)
// 这种写法确保了指令队列中 Compute 和 Copy 是混合的
// =========================================================
void runDepthFirst(float* h_in, float* h_out, float* d_in, float* d_temp, float* d_out, cudaStream_t* streams) {
    printf(">> Mode 2: Depth-First (Interleaved Submission)...\n");

    for (int i = 0; i < N_STREAMS; ++i) {
        int offset = i * CHUNK_SIZE;

        // 像这就把一个流的一生安排得明明白白
        // H2D
        CHECK(cudaMemcpyAsync(&d_in[offset], &h_in[offset],
            CHUNK_SIZE * sizeof(float), cudaMemcpyHostToDevice, streams[i]));

        // Kernel A
        preprocessKernel << <CHUNK_SIZE / 256, 256, 0, streams[i] >> > (&d_in[offset], &d_temp[offset], CHUNK_SIZE);

        // Kernel B
        processKernel << <CHUNK_SIZE / 256, 256, 0, streams[i] >> > (&d_temp[offset], &d_out[offset], CHUNK_SIZE);

        // D2H
        CHECK(cudaMemcpyAsync(&h_out[offset], &d_out[offset],
            CHUNK_SIZE * sizeof(float), cudaMemcpyDeviceToHost, streams[i]));
    }
}

void streamOrderDemo() {
    printf("\n[Advanced Streams] Launch Order Analysis\n");
    size_t bytes = N * sizeof(float);

    // 必须用 Pinned Memory
    float* h_in, * h_out;
    CHECK(cudaMallocHost((void**)&h_in, bytes));
    CHECK(cudaMallocHost((void**)&h_out, bytes));

    float* d_in, * d_temp, * d_out;
    CHECK(cudaMalloc((void**)&d_in, bytes));
    CHECK(cudaMalloc((void**)&d_temp, bytes));
    CHECK(cudaMalloc((void**)&d_out, bytes));

    for (int i = 0; i < N; i++) h_in[i] = 1.0f;

    cudaStream_t streams[N_STREAMS];
    for (int i = 0; i < N_STREAMS; ++i) CHECK(cudaStreamCreate(&streams[i]));

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    // --- Test Mode 1 ---
    CHECK(cudaDeviceSynchronize()); // 确保干净
    cudaEventRecord(start);
    runBreadthFirst(h_in, h_out, d_in, d_temp, d_out, streams);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_breadth = 0;
    cudaEventElapsedTime(&ms_breadth, start, stop);
    printf("Breadth-First Time: %.3f ms\n", ms_breadth);

    // --- Test Mode 2 ---
    CHECK(cudaDeviceSynchronize()); // 确保干净
    cudaEventRecord(start);
    runDepthFirst(h_in, h_out, d_in, d_temp, d_out, streams);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_depth = 0;
    cudaEventElapsedTime(&ms_depth, start, stop);
    printf("Depth-First Time:   %.3f ms\n", ms_depth);

    printf("Speedup: %.2fx\n", ms_breadth / ms_depth);
    if (ms_breadth / ms_depth < 1.1) {
        printf("NOTE: If speedup is low, your GPU scheduler might be very smart,\n");
        printf("OR the WDDM driver is serializing everything equally.\n");
        printf("Check Nsight Systems timeline to see the real difference!\n");
    }

    // Cleanup
    for (int i = 0; i < N_STREAMS; ++i) cudaStreamDestroy(streams[i]);
    cudaFreeHost(h_in); cudaFreeHost(h_out);
    cudaFree(d_in); cudaFree(d_temp); cudaFree(d_out);
    cudaEventDestroy(start); cudaEventDestroy(stop);
}