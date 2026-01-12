#pragma once
// Level 2.1 收官：矩阵乘法对比
// 包含：朴素版本 (Naive) vs 网格跨步版本 (Grid-Stride)
void matrixMulDemo();

// Level 2.1 收官：通用矩阵乘法 (General Matrix Multiplication - GEMM)
// 支持 C(M, N) = A(M, K) * B(K, N)
void matrixMulGeneralDemo();