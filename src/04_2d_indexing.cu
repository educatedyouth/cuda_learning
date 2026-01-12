#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include "../include/cuda_utils.h"
#include "../include/04_2d_indexing.h"
#include "device_launch_parameters.h"
// 【Kernel】二维矩阵加法
__global__ void matrixAddKernel(const float* A, const float* B, float* C, int nx, int ny) {
    // 1. 计算 X 轴坐标 (Column Index)
    // 逻辑：当前 block 在 x 方向是第几个 * block 的宽度 + 当前 thread 在 x 方向的偏移
    int ix = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. 计算 Y 轴坐标 (Row Index)
    // 逻辑：同理，只不过是在 y 方向
    int iy = blockIdx.y * blockDim.y + threadIdx.y;

    // 3. 边界保护 (Boundary Check) —— 2.1 的核心挑战
    // 假设矩阵是 100x100，但 Block 是 16x16。
    // Grid 会是 7x7 (因为 7*16=112 > 100)。
    // 那么 ix 在 [100, 111] 或 iy 在 [100, 111] 范围内的线程必须停止，
    // 否则它们会去读写不属于矩阵的内存，导致越界崩溃。
    if (ix < nx && iy < ny) {
        // 4. 将 2D 坐标映射回 1D 物理内存地址 (Row-Major)
        int idx = iy * nx + ix;

        // 执行计算
        C[idx] = A[idx] + B[idx];
    }
}

void matrixAdd2DDemo() {
    printf("[2D Indexing] Starting Matrix Addition...\n");

    // 定义矩阵大小：比如 2048 x 2048 (400万个元素)
    // 故意选一个不是 32 倍数的数字，比如 2000 x 2000，来测试边界保护
    int nx = 2000;
    int ny = 2000;
    size_t nBytes = nx * ny * sizeof(float);

    // Host 内存分配
    std::vector<float> h_A(nx * ny, 1.0f); // 全是 1.0
    std::vector<float> h_B(nx * ny, 2.0f); // 全是 2.0
    std::vector<float> h_C(nx * ny, 0.0f); // 结果容器

    // Device 内存分配
    float* d_A, * d_B, * d_C;
    CHECK(cudaMalloc((void**)&d_A, nBytes));
    CHECK(cudaMalloc((void**)&d_B, nBytes));
    CHECK(cudaMalloc((void**)&d_C, nBytes));

    // 数据拷贝 H2D
    CHECK(cudaMemcpy(d_A, h_A.data(), nBytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B.data(), nBytes, cudaMemcpyHostToDevice));

    // ---------------------------------------------------------
    // 【关键点】定义 2D 的 Block 和 Grid
    // ---------------------------------------------------------

    // 1. 定义 Block 大小
    // 通常使用 16x16 (=256 threads) 或 32x8 (=256 threads)
    // 为什么不用 32x32？因为 32*32=1024，刚达上限，灵活性差。
    dim3 block(16, 16);

    // 2. 定义 Grid 大小
    // 公式：(总长度 + block长度 - 1) / block长度
    // 这保证了 Grid 哪怕大一点点，也能覆盖所有数据
    dim3 grid(
        (nx + block.x - 1) / block.x,
        (ny + block.y - 1) / block.y
    );

    printf("Matrix size: %d x %d\n", nx, ny);
    printf("Block dim: (%d, %d)\n", block.x, block.y);
    printf("Grid dim:  (%d, %d)\n", grid.x, grid.y);

    // 启动 Kernel
    matrixAddKernel << <grid, block >> > (d_A, d_B, d_C, nx, ny);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // 拷回数据 D2H
    CHECK(cudaMemcpy(h_C.data(), d_C, nBytes, cudaMemcpyDeviceToHost));

    // 验证结果
    // 抽样检查几个点
    bool correct = true;
    if (h_C[0] != 3.0f) correct = false;                  // 左上角
    if (h_C[nx * ny - 1] != 3.0f) correct = false;            // 右下角
    if (h_C[nx * 5 + 5] != 3.0f) correct = false;           // 中间某点

    if (correct) {
        printf("SUCCESS! Matrix Add calculated correctly.\n");
    }
    else {
        printf("FAIL! Result is wrong.\n");
    }

    // 释放内存
    CHECK(cudaFree(d_A));
    CHECK(cudaFree(d_B));
    CHECK(cudaFree(d_C));
}

// ---------------------------------------------------------
// 新增部分：2D Grid-Stride Loop
// ---------------------------------------------------------

// 【Kernel】支持任意大小矩阵的 2D 跨步版本
__global__ void matrixAddGridStride2DKernel(const float* A, const float* B, float* C, int nx, int ny) {
    // 1. 计算起始点 (Start X, Start Y)
    int start_x = blockIdx.x * blockDim.x + threadIdx.x;
    int start_y = blockIdx.y * blockDim.y + threadIdx.y;

    // 2. 计算步长 (Stride X, Stride Y)
    // 这里的 stride 就是整个 Grid 在 X 和 Y 方向覆盖的范围
    int stride_x = gridDim.x * blockDim.x;
    int stride_y = gridDim.y * blockDim.y;

    // 3. 双重循环：在 Y 方向和 X 方向上跳跃
    // 外层循环：负责在 Y 轴上移动 "窗口"
    // 这样做还有一个好处就是不用判断边界
    for (int y = start_y; y < ny; y += stride_y) {
        // 内层循环：负责在 X 轴上移动 "窗口"
        for (int x = start_x; x < nx; x += stride_x) {
            // 映射到 1D 线性内存
            int idx = y * nx + x;
            // 计算
            C[idx] = A[idx] + B[idx];
        }
    }
}

void matrixAdd2DGridStrideDemo() {
    printf("\n[2D Grid-Stride] Starting huge matrix calculation...\n");

    // 1. 定义一个超大矩阵：4096 x 4096 (1600万元素)
    // 如果用 1:1 映射，需要启动 1600 万个线程
    int nx = 4096;
    int ny = 4096;
    size_t nBytes = nx * ny * sizeof(float);

    // Host 分配
    std::vector<float> h_A(nx * ny, 1.0f);
    std::vector<float> h_B(nx * ny, 2.0f);
    std::vector<float> h_C(nx * ny, 0.0f);

    // Device 分配
    float* d_A, * d_B, * d_C;
    CHECK(cudaMalloc((void**)&d_A, nBytes));
    CHECK(cudaMalloc((void**)&d_B, nBytes));
    CHECK(cudaMalloc((void**)&d_C, nBytes));
    CHECK(cudaMemcpy(d_A, h_A.data(), nBytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B.data(), nBytes, cudaMemcpyHostToDevice));

    // ---------------------------------------------------------
    // 【关键】固定 Grid 大小，不随矩阵变大而变大
    // ---------------------------------------------------------
    dim3 block(32, 32); // 1024 线程/Block (打满 Block 上限)

    // 我们故意限制 Grid 只启动 32x32 个 Block
    // 总线程数 = (32*32) * (32*32) = 1048576 (约 100 万线程)
    // 但是我们的数据有 1600 万！
    // 这意味着每个线程平均要处理 16 个元素。
    dim3 grid(32, 32);

    printf("Matrix Size: %d x %d (%.2f Million pixels)\n", nx, ny, (float)(nx * ny) / 1e6);
    printf("Total Threads launched: %d (%.2f Million)\n",
        grid.x * grid.y * block.x * block.y,
        (float)(grid.x * grid.y * block.x * block.y) / 1e6);
    printf("Strategy: Each thread handles multiple pixels.\n");

    // 启动 Kernel
    matrixAddGridStride2DKernel << <grid, block >> > (d_A, d_B, d_C, nx, ny);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    // 拷回验证
    CHECK(cudaMemcpy(h_C.data(), d_C, nBytes, cudaMemcpyDeviceToHost));

    // 验证逻辑
    if (h_C[nx * ny - 1] == 3.0f) {
        printf("SUCCESS! 2D Grid-Stride calculated correctly.\n");
    }
    else {
        printf("FAIL! Last element is %f\n", h_C[nx * ny - 1]);
    }

    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_C));
}