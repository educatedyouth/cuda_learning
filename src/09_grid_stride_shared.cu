#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include <cmath>
#include "../include/cuda_utils.h"
#include "../include/09_grid_stride_shared.h"
#include "device_launch_parameters.h"
// 半径 (Radius): 左右各取多少个邻居
#define RADIUS 3
#define BLOCK_SIZE 1024 // 你的最爱，一维拉满

// 【1D Stencil Kernel】
// 这里的 Shared Memory 必须比 Block 大，因为要存左右两边的 "Halo" 数据
__global__ void stencil1DKernel(const float* in, float* out, int n) {
    // 1. 定义 Shared Memory
    // 大小 = 1024 (中间数据) + 3 (左光晕) + 3 (右光晕)
    __shared__ float temp[BLOCK_SIZE + 2 * RADIUS];

    int g_index = blockIdx.x * blockDim.x + threadIdx.x;
    int l_index = threadIdx.x + RADIUS; // 在 Shared Mem 中的索引（向右偏移 RADIUS）

    // 2. 协作加载 (处理 Halo)
    // 这一步非常关键：不仅要读自己的数据，边界线程还要帮大家读 "隔壁" 的数据

    // A. 读取中心数据 (所有线程都做)
    if (g_index < n) {
        temp[l_index] = in[g_index];
    }
    else {
        temp[l_index] = 0.0f;
    }

    // B. 读取左光晕 (Halo Left)
    // 只有 Block 最左边的几个线程需要干这事
    if (threadIdx.x < RADIUS) {
        // 如果不是全局最左边界
        if (g_index >= RADIUS)
            temp[l_index - RADIUS] = in[g_index - RADIUS];
        else
            temp[l_index - RADIUS] = 0.0f; // 边界填充
    }

    // C. 读取右光晕 (Halo Right)
    // 只有 Block 最右边的几个线程需要干这事
    if (threadIdx.x >= blockDim.x - RADIUS) {
        // 如果不是全局最右边界
        if (g_index + RADIUS < n)
            temp[l_index + RADIUS] = in[g_index + RADIUS];
        else
            temp[l_index + RADIUS] = 0.0f;
    }

    // 3. 同步
    // 必须等待 Halo 数据全部就位
    __syncthreads();

    // 4. 计算
    // 此时所有数据都在 Shared Mem，完全没有 Global Mem 读取了！
    if (g_index < n) {
        float sum = 0.0f;
        // 遍历左右邻居
        for (int offset = -RADIUS; offset <= RADIUS; offset++) {
            sum += temp[l_index + offset];
        }
        out[g_index] = sum / (2 * RADIUS + 1);
    }
}

// Host 调用函数
void run1DStencilDemo() {
    printf("\n[1D Shared Memory] Stencil Convolution...\n");
    int N = 100000000; // 1000万数据
    int bytes = N * sizeof(float);

    // 分配
    float* d_in, * d_out;
    CHECK(cudaMalloc((void**)&d_in, bytes));
    CHECK(cudaMalloc((void**)&d_out, bytes));

    // 初始化：全是 1.0，结果应该也是 1.0
    // 使用 std::vector 初始化大数组可能慢，这里简略
    // 实际项目中可以用 cudaMemset 或写个 init kernel

    dim3 block(BLOCK_SIZE);
    dim3 grid((N + BLOCK_SIZE - 1) / BLOCK_SIZE);

    printf("Launching 1D Kernel with Block=%d...\n", BLOCK_SIZE);

    // 计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    cudaEventRecord(start);
    stencil1DKernel << <grid, block >> > (d_in, d_out, N);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    printf("1D Stencil Time: %.3f ms\n", ms);
    printf("Effective Bandwidth: %.2f GB/s\n", (2.0 * bytes) / ms / 1e6);

    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out));
}