#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <vector>
#include <cmath>
#include "../include/cuda_utils.h"
#include "../include/17_cublas_levels.h"

// cuBLAS 错误检查宏
#define CHECK_CUBLAS(call) \
do { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        printf("CUBLAS Error: %d\n", status); exit(1); \
    } \
} while(0)

// 辅助打印函数
void printVec(const char* name, float* d_ptr, int n) {
    std::vector<float> h_ptr(n);
    cudaMemcpy(h_ptr.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
    printf("%s: [ ", name);
    for (auto v : h_ptr) printf("%.1f ", v);
    printf("]\n");
}

// 打印矩阵工具函数
// name: 矩阵名字
// d_ptr: Device 端指针
// rows: 行数
// cols: 列数
void printMatrix(const char* name, const float* d_ptr, int rows, int cols) {
    // 1. 分配 Host 临时空间
    std::vector<float> h_ptr(rows * cols);

    // 2. 将数据从 Device 拷贝回 Host
    // 注意：拷贝的大小是 元素个数 * sizeof(float)
    cudaError_t err = cudaMemcpy(h_ptr.data(), d_ptr, rows * cols * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        printf("Error copying memory for %s: %s\n", name, cudaGetErrorString(err));
        return;
    }

    // 3. 打印表头
    printf("\nMatrix %s (%d x %d):\n", name, rows, cols);

    // 4. 按行打印 (C/C++ Row-Major 视角)
    for (int i = 0; i < rows; ++i) {
        printf("Row %d: [ ", i);
        for (int j = 0; j < cols; ++j) {
            // 计算线性索引：当前行 * 总列数 + 当前列
            int idx = i * cols + j;
            printf("%6.2f ", h_ptr[idx]);
        }
        printf("]\n");
    }
    printf("\n");
}
void cublasLevelsDemo() {
    printf("\n=== Level 6.1: cuBLAS Hierarchy Demo ===\n");

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    // =============================================================
    // Level 1: Vector-Vector (AXPY)
    // 公式: y = alpha * x + y
    // 场景: 信号叠加 / 梯度更新
    // =============================================================
    printf("\n[Level 1] SAXPY: y = 2.0 * x + y\n");
    int n = 4;
    std::vector<float> h_x = { 1, 2, 3, 4 };
    std::vector<float> h_y = { 10, 10, 10, 10 }; // 结果应该是 12, 14, 16, 18

    float* d_x, * d_y;
    CHECK(cudaMalloc(&d_x, n * sizeof(float)));
    CHECK(cudaMalloc(&d_y, n * sizeof(float)));
    CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_y, h_y.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    float alpha = 2.0f;
    // 注意：alpha 是 Host 端的变量。cuBLAS 默认 PointerMode 是 Host，这很方便。
    //cublasStatus_t cublasSaxpy(
    //    cublasHandle_t handle, // [输入] cuBLAS 上下文句柄
    //    int n,                 // [输入] 向量的元素个数
    //    const float* alpha,    // [输入] 标量 alpha (注意是指针，通常在 Host)
    //    const float* x,        // [输入] 向量 x 的 Device 指针
    //    int incx,              // [输入] x 的步长 (stride)
    //    float* y,              // [输入/输出] 向量 y 的 Device 指针 (结果存在这里)
    //    int incy               // [输入] y 的步长 (stride)
    //)
    CHECK_CUBLAS(cublasSaxpy(handle, n, &alpha, d_x, 1, d_y, 1));

    printVec("AXPY Result", d_y, n);


    // =============================================================
    // Level 2: Matrix-Vector (GEMV)
    // 公式: y = alpha * A * x + beta * y
    // 场景: 波束形成 y = W * x
    // =============================================================
    printf("\n[Level 2] GEMV: y = A * x\n");
    // 定义一个 Row-Major 的矩阵 A (2行 3列)
    // [ 1, 2, 3 ]
    // [ 4, 5, 6 ]
    std::vector<float> h_A = { 1, 2, 3, 4, 5, 6 };
    int rows = 2;
    int cols = 3;

    // 向量 x (长度必须等于 A 的列数 = 3)
    // [ 1 ]
    // [ 1 ]
    // [ 1 ]
    std::vector<float> h_x_gemv = { 1, 1, 1 };

    // 结果向量 y (长度必须等于 A 的行数 = 2)
    // 预期结果: 
    // Row 0: 1*1 + 2*1 + 3*1 = 6
    // Row 1: 4*1 + 5*1 + 6*1 = 15
    std::vector<float> h_y_gemv = { 0, 0 };

    float* d_A, * d_x_gemv, * d_y_gemv;
    CHECK(cudaMalloc(&d_A, h_A.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_x_gemv, h_x_gemv.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_y_gemv, h_y_gemv.size() * sizeof(float)));

    CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_x_gemv, h_x_gemv.data(), h_x_gemv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_y_gemv, h_y_gemv.data(), h_y_gemv.size() * sizeof(float), cudaMemcpyHostToDevice));

    alpha = 1.0f;
    float beta = 0.0f;

    // 【关键 Trick】：Row-Major 适配
    // 内存里: 1, 2, 3, 4, 5, 6
    //
    // 正确做法：
    // 我们告诉 cuBLAS：这个矩阵是 "rows" 行 "cols" 列（即 2行 3列）。
    // Col-Major 视角看: 
    // [ 1  3  5 ]
    // [ 2  4  6 ]
    // 但是！因为你是 Col-Major，你会把内存读成 [1, 2] 第一列， [3, 4] 第二列... 这就乱了。
    // 所以，我们传递 CUBLAS_OP_T (转置)。
    // 意思是："我给你的内存，请你把它当成转置矩阵来读"。
    // 这样，cuBLAS 读取 1, 2, 3 时，认为这是转置后矩阵的一列（转置前的一行）。

    //cublasStatus_t cublasSgemv(
    //    cublasHandle_t handle,   // [输入] 句柄
    //    cublasOperation_t trans, // [输入] A 是否需要转置？(CUBLAS_OP_N / _T / _C)
    //    int m,                   // [输入] 矩阵 A 的行数 (逻辑行数)
    //    int n,                   // [输入] 矩阵 A 的列数 (逻辑列数)
    //    const float* alpha,      // [输入] alpha
    //    const float* A,          // [输入] 矩阵 A 的 Device 指针
    //    int lda,                 // [输入] A 的主维度 (Leading Dimension) -> 巨坑！
    //    const float* x,          // [输入] 向量 x
    //    int incx,                // [输入] x 的步长
    //    const float* beta,       // [输入] beta
    //    float* y,                // [输出] 向量 y
    //    int incy                 // [输入] y 的步长
    //)
    CHECK_CUBLAS(cublasSgemv(
        handle,
        CUBLAS_OP_T,     // 关键：Row-Major 矩阵做 GEMV 必须加转置
        cols, rows,      // 关键：这里要填 (cols, rows) 而不是 (rows, cols)
        // 因为我们在逻辑上转置了，要把原来的“列”当成“行”传进去
        &alpha,
        d_A, cols,       // LDA: 主维度是 cols (因为我们视为转置，列数变成了行宽)
        d_x_gemv, 1,
        &beta,
        d_y_gemv, 1
    ));

    printVec("GEMV Result", d_y_gemv, rows);


    // =============================================================
    // Level 3: Matrix-Matrix (GEMM)
    // 公式: C = alpha * A * B + beta * C
    // 场景: 协方差估计、批量处理
    // =============================================================
    printf("\n[Level 3] GEMM: C = A * B\n");
    // 回顾 Level 6.0 的 Trick: 计算 C = B * A (Swap大法)
    // A (2x3):
    // [ 1, 2, 3 ]
    // [ 4, 5, 6 ]
    // B (3x2):
    // [ 1, 2 ]
    // [ 3, 4 ]
    // [ 5, 6 ]
    // C (2x2) 预期:
    // [ 1*1+2*3+3*5=22, 1*2+2*4+3*6=28 ]
    // [ 4*1+5*3+6*5=49, 4*2+5*4+6*6=64 ]

    std::vector<float> h_B = { 
        1, 2,
        3, 4,
        5, 6 
    };
    std::vector<float> h_C(4, 0);
    float* d_B, * d_C;
    CHECK(cudaMalloc(&d_B, h_B.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_C, h_C.size() * sizeof(float)));
    CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice));

    int m_gemm = 2; // C rows or A rows
	int n_gemm = 2; // C cols or B cols
    int k_gemm = 3; // A cols or B rows

    // 使用 Swap Trick: A * B = cublasSgemm(B, A)
    // A -> d_B (参数里的 A 指针指向 B 数据)
    // B -> d_A (参数里的 B 指针指向 A 数据)
    // m -> n_gemm
    // n -> m_gemm
    // k -> k_gemm

    //cublasStatus_t cublasSgemm(
    //    cublasHandle_t handle,    // 句柄
    //    cublasOperation_t transa, // A 是否转置
    //    cublasOperation_t transb, // B 是否转置
    //    int m,                    // [结果矩阵 C] 的行数
    //    int n,                    // [结果矩阵 C] 的列数
    //    int k,                    // [中间维度] (A的列数 = B的行数)
    //    const float* alpha,       // alpha
    //    const float* A,           // 矩阵 A 数据
    //    int lda,                  // A 的主维度 (跨列步长)
    //    const float* B,           // 矩阵 B 数据
    //    int ldb,                  // B 的主维度
    //    const float* beta,        // beta
    //    float* C,                 // 矩阵 C 数据
    //    int ldc                   // C 的主维度
    //)
    CHECK_CUBLAS(cublasSgemm(
        handle,
		CUBLAS_OP_N, CUBLAS_OP_N, // 我们手动转置，此处不需要转置
        n_gemm, m_gemm, k_gemm,
        &alpha,
        d_B, n_gemm, // B 的宽度
        d_A, k_gemm, // A 的宽度
        &beta,
        d_C, n_gemm  // C 的宽度
    ));

	printMatrix("GEMM Result (Row-Major)", d_C, m_gemm, n_gemm);
    // 清理
    cublasDestroy(handle);
    cudaFree(d_x); cudaFree(d_y);
    cudaFree(d_A); cudaFree(d_x_gemv); cudaFree(d_y_gemv);
    cudaFree(d_B); cudaFree(d_C);
}