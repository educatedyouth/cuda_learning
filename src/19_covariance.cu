#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <vector>
#include "../include/cuda_utils.h"
#include "../include/19_covariance.h"
#include "device_launch_parameters.h"
// 辅助函数：打印矩阵（支持只打印下三角）
void printTriangle(const char* name, const float* d_ptr, int n, bool lower) {
    std::vector<float> h_ptr(n * n);
    cudaMemcpy(h_ptr.data(), d_ptr, n * n * sizeof(float), cudaMemcpyDeviceToHost);

    printf("\nMatrix %s (%dx%d, %s):\n", name, n, n, lower ? "Lower" : "Upper");
    for (int i = 0; i < n; ++i) {
        printf("Row %d: [ ", i);
        for (int j = 0; j < n; ++j) {
            // 根据 Upper/Lower 决定是否打印
            if (lower && j > i) printf(" .   "); // 上三角不打印
            else if (!lower && j < i) printf(" .   "); // 下三角不打印
            else printf("%5.1f ", h_ptr[i * n + j]);
        }
        printf("]\n");
    }
}

#define CHECK_CUBLAS(call) \
do { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        printf("CUBLAS Error: %d\n", status); exit(1); \
    } \
} while(0)

void covarianceDemo() {
    printf("\n[cuBLAS] Covariance & Rank-Update Demo...\n");
    cublasHandle_t handle;
    cublasCreate(&handle);

    // =========================================================
    // 1. SYRK: 批量计算协方差矩阵 R = X * X^T
    // =========================================================
    // 假设: 4 个传感器 (M=4), 3 个快拍 (N=3)
    // Row-Major 数据 X (4x3):
    // [ 1, 1, 1 ] -> Sensor 0 (全1)
    // [ 2, 2, 2 ] -> Sensor 1 (全2)
    // [ 1, 2, 3 ] -> Sensor 2 (递增)
    // [ 0, 0, 0 ] -> Sensor 3 (全0)
    int M = 4; // 传感器数
    int N = 3; // 快拍数

    std::vector<float> h_X = {
        1, 1, 1,
        2, 2, 2,
        1, 2, 3,
        0, 0, 0
    };

    // 结果矩阵 R 是 M x M 的 (4x4)
    std::vector<float> h_R(M * M, 0.0f);

    float* d_X, * d_R;
    CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_R, h_R.size() * sizeof(float)));

    CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice)); // 初始化为0

    // 参数准备
    float alpha = 1.0f; // 这里的 1/N 归一化通常最后做，或者设为 1/N
    float beta = 0.0f;

    CHECK_CUBLAS(cublasSsyrk(
        handle,
        CUBLAS_FILL_MODE_LOWER,
        CUBLAS_OP_T,            // 必须是 OP_T (也就是 A^T * A 模式)
        M,                      // n = M (结果是 M x M)
        N,                      // k = N (中间维度是 N)
        &alpha,
        d_X,                    // A 数据的指针
        N,                      // lda = N
        &beta,
        d_R,                    // C 数据的指针
        M                       // ldc = M
    ));

    // 验证：
    // R[0,0] = row0 * row0 = 1*1+1*1+1*1 = 3
    // R[1,0] = row1 * row0 = 2*1+2*1+2*1 = 6
    // R[1,1] = row1 * row1 = 2*2+2*2+2*2 = 12
    printf("SYRK Result (X * X^T):\n");
    // 注意：因为我们填了 LOWER，但由于 Row/Col Major 的镜像关系，
    // 实际上内存里填充的是 Row-Major 的 UPPER 部分。
    // 我们打印整个矩阵看看
    printTriangle("R", d_R, M, false); // false = print Upper 


    // =========================================================
    // 2. GER: 秩-1 更新 (Rank-1 Update)
    // =========================================================
    // 场景：来了个新数据 x_new = [1, 1, 1, 1]
    // 我们要更新 R = R + x_new * x_new^T
    std::vector<float> h_x_new = { 1, 1, 1, 1 };
    float* d_x_new;
    CHECK(cudaMalloc(&d_x_new, M * sizeof(float)));
    CHECK(cudaMemcpy(d_x_new, h_x_new.data(), M * sizeof(float), cudaMemcpyHostToDevice));

    // --- 核心函数: cublasSger ---
    // 公式: A = alpha * x * y^T + A
    // 这里 x 和 y 是同一个向量，即 x * x^T
    alpha = 1.0f;

    // GER 不需要转置参数，因为它就是向量外积
    // A 的维度是 M x M
    // incx = 1, incy = 1
    CHECK_CUBLAS(cublasSger(
        handle,
        M, M,           // 矩阵 A 的行数和列数
        &alpha,
        d_x_new, 1,     // x 向量
        d_x_new, 1,     // y 向量 (这里也就是 x)
        d_R, M          // A 矩阵 (这里是 R)
    ));

    printf("\nGER Result (After Update):\n");
    // R[0,0] 原来是 3，加上 1*1 = 4
    // R[3,3] 原来是 0，加上 1*1 = 1
    printTriangle("R_new", d_R, M, false);

    cublasDestroy(handle);
    cudaFree(d_X); cudaFree(d_R); cudaFree(d_x_new);
}