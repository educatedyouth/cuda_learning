#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include "../include/cuda_utils.h"
#include "../include/16_unified_vs_zerocopy.h"
#include "device_launch_parameters.h"
#define N (1024 * 1024 * 32) // 32M float (128MB)
#define BLOCK_SIZE 256

// 简单的向量加法
__global__ void vectorAdd(const float* a, const float* b, float* c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

// ---------------------------------------------------------
// 1. Standard: Malloc + Memcpy
// ---------------------------------------------------------
void testStandard() {
    printf(">> Testing Standard (Malloc + Memcpy)...\n");
    size_t bytes = N * sizeof(float);

    float* h_a, * h_b, * h_c;
    float* d_a, * d_b, * d_c;

    // CPU 内存
    h_a = (float*)malloc(bytes);
    h_b = (float*)malloc(bytes);
    h_c = (float*)malloc(bytes);

    // 初始化
    for (int i = 0; i < N; i++) { h_a[i] = 1.0f; h_b[i] = 2.0f; }

    // GPU 内存
    CHECK(cudaMalloc(&d_a, bytes));
    CHECK(cudaMalloc(&d_b, bytes));
    CHECK(cudaMalloc(&d_c, bytes));

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);

    // H2D
    CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    // Kernel
    vectorAdd << <(N + 255) / 256, 256 >> > (d_a, d_b, d_c, N);

    // D2H
    CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("Standard Time: %.3f ms\n", ms);

    // Cleanup
    free(h_a); free(h_b); free(h_c);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
}

// ---------------------------------------------------------
// 2. Unified Memory (Managed)
// ---------------------------------------------------------
void testUnified() {
    printf(">> Testing Unified Memory (Managed)...\n");
    size_t bytes = N * sizeof(float);

    float* m_a, * m_b, * m_c;

    // 【关键】申请托管内存
    // 这个指针既可以在 Host 用，也可以在 Device 用
    CHECK(cudaMallocManaged(&m_a, bytes));
    CHECK(cudaMallocManaged(&m_b, bytes));
    CHECK(cudaMallocManaged(&m_c, bytes));

    // CPU 初始化 (此时数据物理上在 CPU 内存，或者被标记为 CPU 驻留)
    for (int i = 0; i < N; i++) { m_a[i] = 1.0f; m_b[i] = 2.0f; }

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);

    // Kernel 启动！
    // 注意：没有 cudaMemcpy
    // 发生了什么？Kernel 启动时(或访问时)，驱动检测到数据在 CPU，触发缺页，
    // 通过 PCIe 把数据 Page 迁移到 GPU 显存。
    vectorAdd << <(N + 255) / 256, 256 >> > (m_a, m_b, m_c, N);

    // 必须同步！
    // 托管内存不会自动同步，CPU 如果此时去读，可能读到旧数据或触发回迁
    CHECK(cudaDeviceSynchronize());

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("Unified Time:  %.3f ms\n", ms);

    CHECK(cudaFree(m_a)); CHECK(cudaFree(m_b)); CHECK(cudaFree(m_c));
}

// ---------------------------------------------------------
// 3. Zero-Copy (Mapped / Pinned)
// ---------------------------------------------------------
void testZeroCopy() {
    printf(">> Testing Zero-Copy (Mapped)...\n");
    size_t bytes = N * sizeof(float);

    float* h_a, * h_b, * h_c;
    float* d_a, * d_b, * d_c;

    // 【关键1】使用 cudaHostAllocMapped 标志
    // 这告诉驱动：我要把这块 CPU 内存映射到 GPU 地址空间
    CHECK(cudaHostAlloc(&h_a, bytes, cudaHostAllocMapped));
    CHECK(cudaHostAlloc(&h_b, bytes, cudaHostAllocMapped));
    CHECK(cudaHostAlloc(&h_c, bytes, cudaHostAllocMapped));

    for (int i = 0; i < N; i++) { h_a[i] = 1.0f; h_b[i] = 2.0f; }

    // 【关键2】获取对应的 Device 指针
    // 虽然在 UVA (统一虚拟寻址) 下 h_a 可以直接在 GPU 用，
    // 但为了严谨，我们显式获取 device pointer
    CHECK(cudaHostGetDevicePointer(&d_a, h_a, 0));
    CHECK(cudaHostGetDevicePointer(&d_b, h_b, 0));
    CHECK(cudaHostGetDevicePointer(&d_c, h_c, 0));

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);

    // Kernel 启动
    // 注意：没有 cudaMemcpy，也没有数据迁移 (Migration)
    // GPU 线程每次读取 d_a[i]，都是直接发起一个 PCIe 读请求
    vectorAdd << <(N + 255) / 256, 256 >> > (d_a, d_b, d_c, N);

    CHECK(cudaDeviceSynchronize());

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("Zero-Copy Time: %.3f ms\n", ms);

    CHECK(cudaFreeHost(h_a)); CHECK(cudaFreeHost(h_b)); CHECK(cudaFreeHost(h_c));
}
// 新增：GPU 初始化 Kernel
__global__ void initDataKernel(float* a, float* b, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        a[idx] = 1.0f;
        b[idx] = 2.0f;
    }
}

// 修改后的测试函数
void testUnifiedPreWarm() {
    printf(">> Testing Unified Memory (GPU Init / Pre-Warmed)...\n");
    size_t bytes = N * sizeof(float);
    float* m_a, * m_b, * m_c;
    CHECK(cudaMallocManaged(&m_a, bytes));
    CHECK(cudaMallocManaged(&m_b, bytes));
    CHECK(cudaMallocManaged(&m_c, bytes));

    // 1. 【关键变化】用 GPU Kernel 初始化
    // 这时发生了 Page Fault 和迁移，但时间算在 initKernel 头上
    initDataKernel << <(N + 255) / 256, 256 >> > (m_a, m_b, N);
    CHECK(cudaDeviceSynchronize()); // 等待“搬家”完成

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);

    // 2. 正式计算
    // 此时数据已经在显存里了，全是本地访问！
    vectorAdd << <(N + 255) / 256, 256 >> > (m_a, m_b, m_c, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("Unified (Pre-Warmed) Time: %.3f ms (Should be fast!)\n", ms);

    CHECK(cudaFree(m_a)); CHECK(cudaFree(m_b)); CHECK(cudaFree(m_c));
}
void runMemoryTest() {
    testStandard();
    testUnified();
    testZeroCopy();
    testUnifiedPreWarm();
}