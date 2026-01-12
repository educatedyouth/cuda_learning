#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include <cmath> // for fabs
#include "../include/cuda_utils.h"
#include "../include/05_matrix_mul.h"
#include "device_launch_parameters.h"
// 矩阵维度定义 (假定是方阵，方便演示)
// 1024 x 1024 矩阵，约 100万个元素，计算量为 1024^3 ≈ 10亿次乘加
#define WIDTH 1024 

// ---------------------------------------------------------
// 版本 1: 朴素版本 (Naive / One-to-One)
// 思想：一个线程负责计算 C 矩阵中的一个点 (row, col)
// 缺点：如果矩阵太大，Grid 甚至可能放不下；且需要 if 显式判断边界
// ---------------------------------------------------------
__global__ void matrixMulNaiveKernel(const float* A, const float* B, float* C, int N) {
    // 1. 计算当前线程负责的 (row, col)
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. 边界检查 (必须有！)
    if (row < N && col < N) {
        float sum = 0.0f;
        // 3. 核心计算：点积 (Dot Product)
        // 取 A 的第 row 行，B 的第 col 列，对应相乘求和
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ---------------------------------------------------------
// 版本 2: 网格跨步版本 (Grid-Stride Loop / Many-to-One)
// 思想：无论 Grid 多小，线程通过循环“扫荡”完整个 C 矩阵
// 优点：不需要显式 if 边界判断（循环条件代替了）；适应任意大小矩阵
// ---------------------------------------------------------
__global__ void matrixMulGridStrideKernel(const float* A, const float* B, float* C, int N) {
    // 1. 计算起始点
    int start_row = blockIdx.y * blockDim.y + threadIdx.y;
    int start_col = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. 计算步长 (整个 Grid 的覆盖范围)
    int stride_row = gridDim.y * blockDim.y;
    int stride_col = gridDim.x * blockDim.x;

    // 3. 双重网格跨步循环
    // 外层循环：负责覆盖所有行
    for (int row = start_row; row < N; row += stride_row) {
        // 内层循环：负责覆盖所有列
        for (int col = start_col; col < N; col += stride_col) {

            // --- 到了这里，逻辑和朴素版一样，计算 (row, col) 的点积 ---
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[row * N + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}

// ---------------------------------------------------------
// 版本 1: 朴素版本 (Naive) - 通用矩阵乘法
// A: M x K, B: K x N, C: M x N
// ---------------------------------------------------------
__global__ void matrixMulGeneralNaiveKernel(const float* A, const float* B, float* C,
    int M, int N, int K) {
    // 1. 映射逻辑：一个线程负责 C 中的一个点 (row, col)
    // row 对应 M 维度，col 对应 N 维度
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. 边界检查：防止越过 C 的边界 (M, N)
    if (row < M && col < N) {
        float sum = 0.0f;
        // 3. 核心计算：
        // A 的第 row 行 (长度为 K)
        // B 的第 col 列 (长度为 K)
        for (int k = 0; k < K; ++k) {
            // A[row, k] -> 线性索引: row * K + k
            // B[k, col] -> 线性索引: k * N + col
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// ---------------------------------------------------------
// 版本 2: 网格跨步版本 (Grid-Stride Loop) - 通用矩阵乘法
// 适应任意 Grid 大小
// ---------------------------------------------------------
__global__ void matrixMulGeneralGridStrideKernel(const float* A, const float* B, float* C,
    int M, int N, int K) {
    // 1. 起始点 (针对输出矩阵 C 的维度 M x N)
    int start_row = blockIdx.y * blockDim.y + threadIdx.y;
    int start_col = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. 步长 (Grid 在 M 和 N 方向的覆盖宽度)
    int stride_row = gridDim.y * blockDim.y;
    int stride_col = gridDim.x * blockDim.x;

    // 3. 循环覆盖 C 的所有元素
    for (int row = start_row; row < M; row += stride_row) {
        for (int col = start_col; col < N; col += stride_col) {

            // 计算点积 (逻辑同上)
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += A[row * K + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}

// ---------------------------------------------------------
// Host 端逻辑
// ---------------------------------------------------------
void matrixMulDemo() {
    printf("\n[Matrix Mul] Starting comparision (N=%d)...\n", WIDTH);

    int N = WIDTH;
    size_t bytes = N * N * sizeof(float);

    // 1. Host 准备数据
    // 使用 linear layout 模拟 2D 数组
    std::vector<float> h_A(N * N);
    std::vector<float> h_B(N * N);
    std::vector<float> h_C_naive(N * N, 0); // 存放朴素版结果
    std::vector<float> h_C_gsl(N * N, 0);   // 存放跨步版结果

    // 初始化：为了简单，A 全是 1.0，B 全是 0.01
    // 这样结果 C 的每个元素应该是：1.0 * 0.01 * N = 0.01 * 1024 = 10.24
    for (int i = 0; i < N * N; i++) {
        h_A[i] = 1.0f;
        h_B[i] = 0.01f;
    }

    // 2. Device 分配内存
    float* d_A, * d_B, * d_C_naive, * d_C_gsl;
    CHECK(cudaMalloc((void**)&d_A, bytes));
    CHECK(cudaMalloc((void**)&d_B, bytes));
    CHECK(cudaMalloc((void**)&d_C_naive, bytes));
    CHECK(cudaMalloc((void**)&d_C_gsl, bytes));

    // H2D 拷贝
    CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    // 3. 配置参数
    dim3 block(16, 16); // 256 threads per block

    // ==========================================
    // 运行版本 1: Naive (Grid 必须覆盖所有数据)
    // ==========================================
    dim3 gridNaive((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);
    printf("Naive Kernel Launch: Grid(%d, %d)\n", gridNaive.x, gridNaive.y);

    matrixMulNaiveKernel << <gridNaive, block >> > (d_A, d_B, d_C_naive, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // ==========================================
    // 运行版本 2: Grid-Stride (Grid 固定大小)
    // ==========================================
    // 故意用一个很小的 Grid，比如 32x32，远小于矩阵需要的尺寸
    dim3 gridGSL(32, 32);
    printf("GSL   Kernel Launch: Grid(%d, %d) (Fixed Size)\n", gridGSL.x, gridGSL.y);

    matrixMulGridStrideKernel << <gridGSL, block >> > (d_A, d_B, d_C_gsl, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // 4. 拷回对比 D2H
    CHECK(cudaMemcpy(h_C_naive.data(), d_C_naive, bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_C_gsl.data(), d_C_gsl, bytes, cudaMemcpyDeviceToHost));

    // 5. 验证两个版本结果是否一致，且数值正确
    bool success = true;
    for (int i = 0; i < N * N; i++) {
        // 检查数值 (应为 10.24)
        if (fabs(h_C_naive[i] - 10.24f) > 1e-3) {
            printf("Error in Naive: index %d, val %f\n", i, h_C_naive[i]);
            success = false; break;
        }
        // 检查两个版本的一致性
        if (fabs(h_C_naive[i] - h_C_gsl[i]) > 1e-3) {
            printf("Mismatch: index %d, Naive=%f, GSL=%f\n", i, h_C_naive[i], h_C_gsl[i]);
            success = false; break;
        }
    }

    if (success) printf("SUCCESS! Both kernels produced correct results.\n");

    // 清理
    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B));
    CHECK(cudaFree(d_C_naive)); CHECK(cudaFree(d_C_gsl));
}

void matrixMulGeneralDemo() {
    printf("\n[General Matrix Mul] Starting M x K * K x N...\n");

    // 1. 定义三个非对称的维度，模拟真实场景
    // 比如：BatchSize=512, FeatureDim=256, OutputDim=128
    int M = 512; // C 的行数
    int K = 256; // 公共维度
    int N = 128; // C 的列数

    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);

    printf("Dimensions: A(%d x %d) * B(%d x %d) = C(%d x %d)\n", M, K, K, N, M, N);

    // 2. Host 准备
    std::vector<float> h_A(M * K,1.0f);
    std::vector<float> h_B(K * N,0.1f);
    std::vector<float> h_C_naive(M * N, 0);
    std::vector<float> h_C_gsl(M * N, 0);

    // 3. Device 分配
    float* d_A, * d_B, * d_C_naive, * d_C_gsl;
    CHECK(cudaMalloc((void**)&d_A, bytes_A));
    CHECK(cudaMalloc((void**)&d_B, bytes_B));
    CHECK(cudaMalloc((void**)&d_C_naive, bytes_C));
    CHECK(cudaMalloc((void**)&d_C_gsl, bytes_C));

    CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

    // 4. 配置 Grid/Block
    dim3 block(16, 16);

    // --- 运行 Naive 版 ---
    // Grid 必须覆盖 C 的维度 (M, N)
    // x 对应列 (N), y 对应行 (M) -> 这是一个常见的坑，别搞反了
    dim3 gridNaive((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    printf("Naive Launch Grid: (%d, %d)\n", gridNaive.x, gridNaive.y);
    matrixMulGeneralNaiveKernel << <gridNaive, block >> > (d_A, d_B, d_C_naive, M, N, K);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // --- 运行 Grid-Stride 版 ---
    // 使用固定的 Grid，比如 32x32，不管 M, N 是多少
    dim3 gridGSL(32, 32);

    printf("GSL   Launch Grid: (%d, %d) (Fixed)\n", gridGSL.x, gridGSL.y);
    matrixMulGeneralGridStrideKernel << <gridGSL, block >> > (d_A, d_B, d_C_gsl, M, N, K);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // 5. 验证
    CHECK(cudaMemcpy(h_C_naive.data(), d_C_naive, bytes_C, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h_C_gsl.data(), d_C_gsl, bytes_C, cudaMemcpyDeviceToHost));

    float expected = 1.0f * 0.1f * K; // 25.6
    bool success = true;
    for (int i = 0; i < M * N; i++) {
        if (fabs(h_C_naive[i] - expected) > 1e-3) {
            printf("Error Naive at %d: %.4f vs %.4f\n", i, h_C_naive[i], expected);
            success = false; break;
        }
        if (fabs(h_C_gsl[i] - h_C_naive[i]) > 1e-3) {
            printf("Mismatch at %d\n", i);
            success = false; break;
        }
    }

    if (success) printf("SUCCESS! General Matrix Mul Correct.\n");

    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B));
    CHECK(cudaFree(d_C_naive)); CHECK(cudaFree(d_C_gsl));
}