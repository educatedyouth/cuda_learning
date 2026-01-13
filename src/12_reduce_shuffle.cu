#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include <numeric> // for std::accumulate
#include "../include/cuda_utils.h"
#include "../include/12_reduce_shuffle.h"
#include "device_launch_parameters.h"
#define BLOCK_SIZE 256
#define WARP_SIZE 32

// ---------------------------------------------------------
// Device Function: Warp 内的规约 (黑魔法区域)
// 使用 __shfl_down_sync 直接交换寄存器数据
// ---------------------------------------------------------
__inline__ __device__ float warpReduceSum(float val) {
    // 这里的 mask 0xffffffff 表示 Warp 里所有 32 个线程都参与
    // 每次迭代，把 "后面第 offset 个线程" 的值拿过来加给自己
    // 5 步之后，Warp 的第 0 号线程就持有了这 32 个数的总和

    // 16: Thread 0 += Thread 16, Thread 1 += Thread 17...
    val += __shfl_down_sync(0xffffffff, val, 16);
    // 8:  Thread 0 += Thread 8,  Thread 1 += Thread 9...
    val += __shfl_down_sync(0xffffffff, val, 8);
    val += __shfl_down_sync(0xffffffff, val, 4);
    val += __shfl_down_sync(0xffffffff, val, 2);
    val += __shfl_down_sync(0xffffffff, val, 1);

    // 此时，只有 Lane 0 (Warp 里的第一个线程) 的 val 是完整的和
    return val;
}

// ---------------------------------------------------------
// Kernel: Block 级规约
// ---------------------------------------------------------
__global__ void reduceShflKernel(const float* in, float* out, int n) {
    // 1. 每个 Block 的 Shared Memory，用于存储每个 Warp 的结果
    // 256 个线程 -> 8 个 Warp -> 需要 8 个 float
    static __shared__ float shared[WARP_SIZE];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x % WARP_SIZE; // 我在 Warp 内的编号 (0-31)
    int wid = threadIdx.x / WARP_SIZE; // 我属于第几个 Warp

    // 2. Grid-Stride Loop 加载数据 (第一层规约)
    // 每个线程可能处理多个数据，先在寄存器里累加
    float sum = 0.0f;
    for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
        sum += in[i];
    }

    // 3. Warp 级规约 (第二层规约)
    // 现在 sum 是当前线程负责的所有数据的和
    // 我们把它变成当前 Warp 的和
    sum = warpReduceSum(sum);

    // 4. 将 Warp 的结果写入 Shared Memory
    // 只有每个 Warp 的 Lane 0 有效
    if (lane == 0) {
        shared[wid] = sum;
    }

    __syncthreads(); // 等待所有 Warp 写完 Shared Memory

    // 5. Block 级汇聚 (第三层规约)
    // 现在 Shared Memory 里有 (BLOCK_SIZE / 32) 个数（比如 8 个）
    // 我们只需要第 0 个 Warp 来处理这 8 个数

    // 只有第一个 Warp 里的前 (BlockDim/32) 个线程需要干活
    // 实际上就是 Thread 0 ~ Thread 7
    sum = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;

    if (wid == 0) {
        // 第一个 Warp 再次做 Shuffle 规约
        sum = warpReduceSum(sum);
    }

    // 6. 写回 Global Memory
    // 此时，整个 Block 的总和就在 Thread 0 的 sum 里
    if (threadIdx.x == 0) {
        // 这里用 atomicAdd 是因为有多个 Block
        // 如果 Grid 只有 1 个 Block，可以直接 out[0] = sum
        atomicAdd(out, sum);
    }
}

void reduceDemo() {
    printf("\n[Reduction] Warp Shuffle Sum...\n");
    int N = 1 << 24; // 16M float (约 64MB 数据)
    size_t bytes = N * sizeof(float);

    // Host 准备
    std::vector<float> h_in(N, 1.0f); // 全是 1.0
    float h_out = 0.0f;

    float* d_in, * d_out;
    CHECK(cudaMalloc((void**)&d_in, bytes));
    CHECK(cudaMalloc((void**)&d_out, sizeof(float)));

    CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    // Grid 配置
    // Reduction 通常不需要太多的 Block，因为最后一层是 Atomic
    // 但为了并行度，我们还是给足
    dim3 block(BLOCK_SIZE);
    dim3 grid((N + block.x - 1) / block.x);
    // 限制 grid 大小，防止 atomic 冲突太剧烈，通常 1024 个 Block 足够吃满 GPU
    if (grid.x > 1024) grid.x = 1024;

    printf("Reducing %d elements with Grid=%d, Block=%d\n", N, grid.x, block.x);

    // 计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    // 清空输出
    CHECK(cudaMemset(d_out, 0, sizeof(float)));

    cudaEventRecord(start);
    reduceShflKernel << <grid, block >> > (d_in, d_out, N);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    // 拷贝结果
    CHECK(cudaMemcpy(&h_out, d_out, sizeof(float), cudaMemcpyDeviceToHost));

    printf("GPU Time: %.3f ms\n", ms);
    printf("GPU Result: %.2f (Expected: %.2f)\n", h_out, (float)N);

    // 计算带宽 (GB/s) = (读 N * 4 bytes) / time
    double bandwidth = (N * 4e-9) / (ms * 1e-3);
    printf("Effective Bandwidth: %.2f GB/s\n", bandwidth);

    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out));
}