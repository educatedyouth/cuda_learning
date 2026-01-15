#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include <cmath>
#include "../include/cuda_utils.h"
#include "../include/14_streams.h"
#include "device_launch_parameters.h"
#define N (1024 * 1024 * 32) // 32M float 数据 (约 128MB)
#define N_STREAMS 16          // 使用 16 个流
#define CHUNK_SIZE (N / N_STREAMS) // 每个流处理的数据量

// 一个故意加重计算量的 Kernel
// 为了让 Compute 时间 > Copy 时间，这样才能看到完美的重叠
__global__ void heavyCalcKernel(const float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = in[idx];
        // 做一些无意义的繁重计算 (模拟真实负载)
        for (int i = 0; i < 500; ++i) {
            val = sinf(val) * cosf(val) + sqrtf(fabsf(val));
        }
        out[idx] = val;
    }
}

void streamDemo() {
    printf("\n[Streams & Concurrency] Starting...\n");
    size_t bytes = N * sizeof(float);

    // ========================================================
    // 1. 内存分配：必须使用 Pinned Memory
    // ========================================================
    float* h_in, * h_out;
    float* d_in, * d_out;

    // Host 端：使用 cudaMallocHost 替代 malloc
    // 这是一个昂贵的操作，不要在高性能循环里频繁调用，要预先分配
    CHECK(cudaMallocHost((void**)&h_in, bytes));
    CHECK(cudaMallocHost((void**)&h_out, bytes));

    // Device 端
    CHECK(cudaMalloc((void**)&d_in, bytes));
    CHECK(cudaMalloc((void**)&d_out, bytes));

    // 初始化数据
    for (int i = 0; i < N; i++) h_in[i] = 1.0f;

    // ========================================================
    // 2. 创建流
    // ========================================================
    cudaStream_t streams[N_STREAMS];
    for (int i = 0; i < N_STREAMS; ++i) {
        CHECK(cudaStreamCreate(&streams[i]));
    }

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    // ========================================================
    // Baseline: 默认流串行模式 (Serial)
    // ========================================================
    printf("Running Serial Mode (Default Stream)...\n");
    cudaEventRecord(start);

    // 这里的拷贝是同步的 (阻塞 CPU 直到拷贝完成)
    // 就算用 cudaMemcpyAsync，如果不指定流，也是发给 Default Stream (串行)
    CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    heavyCalcKernel << <N / 256, 256 >> > (d_in, d_out, N);

    CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms_serial = 0;
    cudaEventElapsedTime(&ms_serial, start, stop);
    printf("Serial Time: %.3f ms\n", ms_serial);

    // ========================================================
    // Optimized: 异步多流流水线 (Overlap)
    // ========================================================
    printf("Running Async Pipeline Mode (%d Streams)...\n", N_STREAMS);

    // 重置结果
    for (int i = 0; i < N; i++) h_out[i] = 0.0f;

    cudaEventRecord(start);

    // 【核心循环】
    // 宽度优先 (Breadth-First) vs 深度优先 (Depth-First)
    // 这里采用最经典的“分块循环”写法
    int chunk_len = CHUNK_SIZE;

    for (int i = 0; i < N_STREAMS; ++i) {
        // 计算当前 Chunk 的偏移量
        int offset = i * chunk_len;

        // 1. 异步拷贝 H2D (Host to Device)
        // 关键参数：streams[i] -> 放入第 i 个队列
        CHECK(cudaMemcpyAsync(&d_in[offset], &h_in[offset],
            chunk_len * sizeof(float),
            cudaMemcpyHostToDevice,
            streams[i]));

        // 2. 异步 Kernel Launch
        // 关键参数：streams[i]
        heavyCalcKernel << <chunk_len / 256, 256, 0, streams[i] >> >
            (&d_in[offset], &d_out[offset], chunk_len);

        // 3. 异步拷贝 D2H (Device to Host)
        // 关键参数：streams[i]
        CHECK(cudaMemcpyAsync(&h_out[offset], &d_out[offset],
            chunk_len * sizeof(float),
            cudaMemcpyDeviceToHost,
            streams[i]));
        // 【新增】每发完一个流，像催命一样催驱动一下
        // cudaStreamQuery 不会阻塞 CPU，但会迫使驱动把手里的命令推给 GPU
        cudaStreamQuery(streams[i]);
    }

    // 此时，CPU 已经把所有任务发给了 GPU，循环瞬间结束。
    // GPU 正在后台疯狂地调度。

    cudaEventRecord(stop);
    cudaEventSynchronize(stop); // 等待所有流的所有任务都做完

    float ms_async = 0;
    cudaEventElapsedTime(&ms_async, start, stop);
    printf("Async Time:  %.3f ms\n", ms_async);
    printf("Speedup: %.2fx\n", ms_serial / ms_async);

    // ========================================================
    // 清理资源
    // ========================================================
    for (int i = 0; i < N_STREAMS; ++i) {
        cudaStreamDestroy(streams[i]);
    }
    // 只有用 cudaMallocHost 分配的，才能用 cudaFreeHost 释放
    cudaFreeHost(h_in);
    cudaFreeHost(h_out);
    cudaFree(d_in);
    cudaFree(d_out);
    cudaEventDestroy(start); cudaEventDestroy(stop);
}