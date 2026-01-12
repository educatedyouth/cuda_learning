#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include "../include/cuda_utils.h"
#include "../include/03_grid_stride.h"
#include "device_launch_parameters.h"
// 【Kernel】GPU 核函数
// 任务：计算 y = x * 2
// 注意：这里没有传 N 进去告诉它只处理一个，而是传 N 进去告诉它循环边界
__global__ void doubleElementsKernel(int* data, int N) {
    // 1. 计算当前线程的全局唯一 ID (起始位置)
    // blockIdx.x * blockDim.x: 前面有多少个完整的 Block
    // threadIdx.x: 我在这个 Block 里排老几
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. 计算步长 (Stride)
    // gridDim.x * blockDim.x: 整个 Grid 一共有多少个线程
    int stride = gridDim.x * blockDim.x;

    // 3. 网格跨步循环 (Grid-Stride Loop)
    // 即使 idx 一开始就 >= N (线程比数据多)，循环条件也能自动拦截，不越界。
    // 如果数据比线程多 (N > stride)，线程处理完 data[idx] 后，
    // 会跳跃 stride 个位置，处理 data[idx + stride]。
    for (int i = idx; i < N; i += stride) {
        data[i] *= 2;

        // (可选) 调试用：打印前几个线程的行为
        // 注意：printf 在 GPU 上不仅慢，而且有缓冲区限制，正式版要删掉
        if (i < 5) {
            printf("Thread %d processed index %d\n", idx, i);
        }
    }
}

// Host 端封装
void gridStrideDemo() {
    printf("[Grid-Stride] Starting...\n");

    // 1. 定义一个稍微大一点的数据量，比如 10000
    // 我们故意只启动很少的线程，看看能不能处理完
    const int N = 10000;
    const int bytes = N * sizeof(int);

    // 2. 准备数据
    std::vector<int> h_data(N);
    for (int i = 0; i < N; ++i) h_data[i] = i;

    int* d_data = nullptr;
    CHECK(cudaMalloc((void**)&d_data, bytes));
    CHECK(cudaMemcpy(d_data, h_data.data(), bytes, cudaMemcpyHostToDevice));

    // 3. 配置启动参数 (最关键的一步)
    // 我们故意限制 Block 大小和 Grid 大小
    int blockSize = 256; // 常用值

    // GridSize 计算公式：
    // (N + blockSize - 1) / blockSize 是为了覆盖所有数据的一次性算法
    // 但为了演示 Grid-Stride Loop 的强大，我们故意把它设小一点！
    // 比如：我们只启动 32 个 Block。
    // 总线程数 = 32 * 256 = 8192。
    // 数据量 = 10000。
    // 这意味着每个线程至少要处理 1-2 个元素。
    int gridSize = 32;

    // 在实际高性能代码中，GridSize 通常设为 (N + blockSize - 1) / blockSize
    // 或者根据 SM 数量来计算 (SMs * 32 等)
    // 但 Grid-Stride Loop 保证了无论 gridSize 是多少，结果都对。

    printf("Launching kernel with Grid=%d, Block=%d (Total Threads=%d) for N=%d...\n",
        gridSize, blockSize, gridSize * blockSize, N);

    doubleElementsKernel << <gridSize, blockSize >> > (d_data, N);

    // 检查 Kernel 是否启动失败 (比如 Grid 设太大了)
    CHECK(cudaGetLastError());

    // 4. 等待 GPU 完成 (因为 Kernel 是异步的)
    CHECK(cudaDeviceSynchronize());

    // 5. 拷回检查
    CHECK(cudaMemcpy(h_data.data(), d_data, bytes, cudaMemcpyDeviceToHost));

    // 验证
    bool success = true;
    for (int i = 0; i < N; ++i) {
        if (h_data[i] != i * 2) {
            printf("Error at %d: Expected %d, Got %d\n", i, i * 2, h_data[i]);
            success = false;
            break;
        }
    }
    if (success) printf("SUCCESS! Grid-Stride Loop works.\n");

    CHECK(cudaFree(d_data));
}