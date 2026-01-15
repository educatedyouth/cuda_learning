#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <vector>
#include "../include/cuda_utils.h"
#include "../include/18_batched_gemm.h"
// 引用之前的辅助函数
extern void printMatrix(const char* name, const float* d_ptr, int rows, int cols);

void batchedGemmDemo() {
    printf("\n[cuBLAS] Strided Batched GEMM Demo...\n");

    // =============================================================
    // 场景设定: 1000000 个 Batch
    // 每一个 Batch 做 C(2x2) = A(2x3) * B(3x2)
    // =============================================================
    int m = 2; // C rows or A rows
    int n = 2; // C cols or B cols
    int k = 3; // A cols or B rows
    int batch_count = 1000'000'00;

    // =============================================================
    // 1. 准备数据 (Row-Major, 紧密排列)
    // =============================================================

    // 矩阵 A: 1000000 个 (2x3) 的矩阵
    // Batch 偶: 全是 1
    // Batch 奇: 全是 2
    size_t E = 6;

    std::vector<float> h_A(batch_count * E);

    for (size_t b = 0; b < batch_count; ++b) {
        float v = (b % 2 == 0) ? 1.0f : 2.0f;
        std::fill_n(h_A.data() + b * E, E, v);
    }

    // 矩阵 B: 1000000 个 (3x2) 的矩阵
    // Batch 偶: 全是 1
    // Batch 奇: 全是 3
    std::vector<float> h_B(batch_count * E);

    for (size_t b = 0; b < batch_count; ++b) {
        float v = (b % 2 == 0) ? 1.0f : 3.0f;
        std::fill_n(h_B.data() + b * E, E, v);
    }

    // 矩阵 C: 1000000 个 (2x2) 的结果
    // Batch 0 预期: 1*1+1*1+1*1 = 3 (每个元素都是 3)
    // Batch 1 预期: 2*3+2*3+2*3 = 18 (每个元素都是 18)
    E = 4;
    std::vector<float> h_C(batch_count * E, 0.0f);

    // =============================================================
    // 2. GPU 内存
    // =============================================================
    float* d_A, * d_B, * d_C;
    CHECK(cudaMalloc(&d_A, h_A.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_B, h_B.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_C, h_C.size() * sizeof(float)));

    CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice));

    // =============================================================
    // 3. 计算 Stride (步长)
    // =============================================================
    // 这里的 stride 是指：从 A[0] 的起点跳到 A[1] 的起点，有多少个 float
    // 因为我们是紧密排列的，所以 stride = 元素个数
    long long int strideA = m * k; // 2 * 3 = 6
    long long int strideB = k * n; // 3 * 2 = 6
    long long int strideC = m * n; // 2 * 2 = 4

    // =============================================================
    // 4. cuBLAS Strided Batched GEMM
    // =============================================================
    cublasHandle_t handle;
    cublasCreate(&handle);
    float alpha = 1.0f;
    float beta = 0.0f;

    // 【关键】Swap Trick for Row-Major
    // 我们要算 C = A * B
    // 我们让 cuBLAS 算 C^T = B^T * A^T -> 即调用 gemm(B, A)

    // 参数填空：
    // m -> n (2)
    // n -> m (2)
    // k -> k (3)
    // A -> d_B, lda -> B_width (n=2), strideA -> strideB
    // B -> d_A, ldb -> A_width (k=3), strideB -> strideA
    // C -> d_C, ldc -> C_width (n=2), strideC -> strideC
    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    cudaEventRecord(start);
    cublasSgemmStridedBatched(
        handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        n, m, k,                // 维度互换
        &alpha,
        d_B, n, strideB,        // 第一个矩阵填 B 的信息
        d_A, k, strideA,        // 第二个矩阵填 A 的信息
        &beta,
        d_C, n, strideC,        // 结果矩阵填 C 的信息
        batch_count             // 批次数
    );
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("Batched GEMM Time:  %.3f ms\n", ms);
    // =============================================================
    // 5. 验证结果
    // =============================================================
    // 打印 Batch 0 (应该全是 3.0)
    printMatrix("C [Batch 0]", d_C, m, n);

    // 打印 Batch 1 (应该全是 18.0)
    // 我们需要把指针手动偏移 strideC 个位置，才能打印第二个矩阵
    printMatrix("C [Batch 1]", d_C + strideC, m, n);

    cublasDestroy(handle);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
}