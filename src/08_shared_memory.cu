#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include <cmath>
#include "../include/cuda_utils.h"
#include "../include/08_shared_memory.h"
#include "device_launch_parameters.h"
// 定义 TILE_WIDTH
// 通常设为 16 或 32。
// 因为 Shared Memory 有限，且 Block 最大线程数通常为 1024 (32x32)。
#define TILE_WIDTH 32

// ---------------------------------------------------------
// Kernel: 分块矩阵乘法 (Tiled Matrix Multiplication)
// 利用 Shared Memory 减少 Global Memory 访问
// ---------------------------------------------------------
__global__ void matrixMulSharedKernel(const float* A, const float* B, float* C,
    int M, int N, int K) {
    // 1. 定义 Shared Memory
    // 它的作用域是整个 Block，同一个 Block 的线程共享这块内存
    __shared__ float ds_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float ds_B[TILE_WIDTH][TILE_WIDTH];

    // 2. 线程索引简化
    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;

    // 3. 计算当前线程负责计算的 C 的坐标 (Row, Col)
    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;

    float C_val = 0.0f;

    // 4. 核心循环：在 K 维度上，以 TILE_WIDTH 为步长移动
    // 就像把长条形的 A(Row, :) 和长条形的 B(:, Col) 切成一段一段的
    // ph (Phase) 代表当前处理第几个 Tile
    for (int ph = 0; ph < (K + TILE_WIDTH - 1) / TILE_WIDTH; ++ph) {

        // ==============================================
        // 阶段 A: 协作加载数据 (Global -> Shared)
        // ==============================================

        // 每个线程负责加载 A 中的一个元素和 B 中的一个元素
        // 逻辑：将 Shared Memory 的 [ty][tx] 映射到 Global Memory 的对应位置

        // A 的加载索引：
        // 行 = Row (不变)
        // 列 = 当前阶段偏移 (ph * TILE) + 自己的横向偏移 (tx)
        int A_col = ph * TILE_WIDTH + tx;
        ds_A[ty][tx] = A[Row * K + A_col];

        // B 的加载索引：
        // 行 = 当前阶段偏移 (ph * TILE) + 自己的纵向偏移 (ty)
        // 列 = Col (不变)
        int B_row = ph * TILE_WIDTH + ty;
        ds_B[ty][tx] = B[B_row * N + Col];

        // 【关键】同步屏障
        // 必须等待 Block 内所有线程都把自己负责的那 2 个数搬运完了，
        // 才能开始下面的计算。否则有的线程会读到脏数据。
        __syncthreads();

        // ==============================================
        // 阶段 B: 在 Shared Memory 上计算
        // ==============================================

        // 此时，ds_A 和 ds_B 就在芯片内部的高速缓存里
        for (int k = 0; k < TILE_WIDTH; ++k) {
            // 这里全是 Shared Memory 访问，极快！
            C_val += ds_A[ty][k] * ds_B[k][tx];
        }

        // 【关键】再次同步
        // 必须等待所有线程都算完了当前的 Tile，才能进入下一次循环
        // 否则跑得快的线程会进入下一次加载，覆盖掉还没被跑得慢的线程使用的数据。
        __syncthreads();
    }

    // 5. 写回结果
    if (Row < M && Col < N) {
        C[Row * N + Col] = C_val;
    }
}

// ---------------------------------------------------------
// 朴素版本 (用于对照性能)
// ---------------------------------------------------------
__global__ void matrixMulNaiveKernel_L3(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
#define TILE_WIDTH 32

// 【终极形态】Grid-Stride + Shared Memory Tiling
// 即使 Grid 设置得很小（比如只设为 SM 的数量），它也能通过循环处理完巨大的矩阵
__global__ void matrixMulGridStrideSharedKernel(const float* A, const float* B, float* C,
    int M, int N, int K) {
    __shared__ float ds_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float ds_B[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x; int by = blockIdx.y;
    int tx = threadIdx.x; int ty = threadIdx.y;

    // 1. Grid-Stride Loop: 负责在 C 矩阵的 "输出块" 之间跳跃
    // 如果 Grid 只有 (1,1)，这个循环会遍历整个 C 矩阵的所有 32x32 块
    for (int row_base = by * TILE_WIDTH; row_base < M; row_base += gridDim.y * TILE_WIDTH) {
        for (int col_base = bx * TILE_WIDTH; col_base < N; col_base += gridDim.x * TILE_WIDTH) {

            // 当前线程负责计算 C 中的哪个点
            int Row = row_base + ty;
            int Col = col_base + tx;
            float C_val = 0.0f;

            // 2. K-Dimension Loop: 负责在一个点上累加 (Tiling 核心)
            // 这里就是之前的 Shared Memory 逻辑，把 K 维切成小段
            for (int ph = 0; ph < (K + TILE_WIDTH - 1) / TILE_WIDTH; ++ph) {

                // 协作加载 A
                int A_col = ph * TILE_WIDTH + tx;
                if (Row < M && A_col < K)
                    ds_A[ty][tx] = A[Row * K + A_col];
                else
                    ds_A[ty][tx] = 0.0f;

                // 协作加载 B
                int B_row = ph * TILE_WIDTH + ty;
                if (B_row < K && Col < N)
                    ds_B[ty][tx] = B[B_row * N + Col];
                else
                    ds_B[ty][tx] = 0.0f;

                __syncthreads();

                // 计算
                for (int k = 0; k < TILE_WIDTH; ++k) {
                    C_val += ds_A[ty][k] * ds_B[k][tx];
                }

                __syncthreads();
            }

            // 写回 C
            if (Row < M && Col < N) {
                C[Row * N + Col] = C_val;
            }
        }
    }
}
void sharedMemoryMatMulDemo() {
    printf("\n[Shared Memory MatMul] Starting...\n");

    // 1. 设置矩阵大小 (2048 x 2048)
    // 只有矩阵够大，Shared Memory 的优势才能体现出来
    int M = 20480;
    int N = 2048;
    int K = 20480;

    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);

    // 2. 准备数据
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(K * N, 0.01f);
    std::vector<float> h_C_naive(M * N);
    std::vector<float> h_C_shared(M * N);

    float* d_A, * d_B, * d_C;
    CHECK(cudaMalloc((void**)&d_A, bytes_A));
    CHECK(cudaMalloc((void**)&d_B, bytes_B));
    CHECK(cudaMalloc((void**)&d_C, bytes_C));
    CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

    // 3. 配置参数
    // Block 大小必须和 TILE_WIDTH 匹配 (16x16)
    dim3 block(TILE_WIDTH, TILE_WIDTH);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    printf("Matrix: %d x %d x %d\n", M, K, N);
    printf("Block:  %d x %d\n", block.x, block.y);
    printf("Grid:   %d x %d\n", grid.x, grid.y);

    // 计时器
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    float ms_naive = 0, ms_shared = 0;

    // ----------------------------------------
    // 运行 Naive 版本
    // ----------------------------------------
    cudaEventRecord(start);
    matrixMulNaiveKernel_L3 << <grid, block >> > (d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_naive, start, stop);
    CHECK(cudaGetLastError());

    // 拷回验证 Naive
    CHECK(cudaMemcpy(h_C_naive.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));
    printf("Naive Kernel Time:  %.3f ms\n", ms_naive);

    // ----------------------------------------
    // 运行 Shared Memory 版本
    // ----------------------------------------
    // 清空 d_C 以示公正
    cudaMemset(d_C, 0, bytes_C);

    cudaEventRecord(start);
    matrixMulSharedKernel << <grid, block >> > (d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms_shared, start, stop);
    CHECK(cudaGetLastError());

    // 拷回验证 Shared
    CHECK(cudaMemcpy(h_C_shared.data(), d_C, bytes_C, cudaMemcpyDeviceToHost));
    printf("Shared Kernel Time: %.3f ms (Speedup: %.2fx)\n", ms_shared, ms_naive / ms_shared);

    // 4. 验证正确性
    bool correct = true;
    for (int i = 0; i < M * N; i++) {
        if (std::abs(h_C_naive[i] - h_C_shared[i]) > 1e-3) {
            printf("Mismatch at %d: Naive=%f, Shared=%f\n", i, h_C_naive[i], h_C_shared[i]);
            correct = false;
            break;
        }
    }
    if (correct) printf("SUCCESS! Results match.\n");

    // 清理
    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_C));
    cudaEventDestroy(start); cudaEventDestroy(stop);
}