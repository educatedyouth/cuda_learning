#include <cuda_runtime.h>
#include <cufft.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <vector>
#include <cmath>
#include "../include/cuda_utils.h"

// ============================================================
// Kernel: 计算功率谱 Power = Real^2 + Imag^2
// ============================================================
__global__ void powerSpectrumKernel(cufftComplex* freq_data, float* power_data, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float r = freq_data[idx].x;
        float i = freq_data[idx].y;
        power_data[idx] = r * r + i * i;
    }
}

// ============================================================
// 主函数：CFAR Pre-processing Pipeline
// ============================================================
void cfarPreprocessDemo() {
    printf("\n[Level 6 Final] CFAR Pre-processing Pipeline (128 Pulses)...\n");

    // 1. 参数定义
    int N_PULSES = 128;      // 总脉冲数
    int N_SAMPLES = 2048;    // 每个脉冲采样点 (实数)
    int N_STREAMS = 4;       // 4个流

    // R2C 后频域长度 (N/2 + 1) 1025
    int N_COMPLEX = N_SAMPLES / 2 + 1;

    // 每个流处理的脉冲数 (Batch Size per Stream)
    int BATCH_PER_STREAM = N_PULSES / N_STREAMS; // 32

    // 2. 资源分配
    // 输入: 128 x 2048 (float)
    size_t size_input = N_PULSES * N_SAMPLES * sizeof(float);
    // 频域: 128 x 1025 (complex)
    size_t size_freq = N_PULSES * N_COMPLEX * sizeof(cufftComplex);
    // 功率: 128 x 1025 (float)
    size_t size_power = N_PULSES * N_COMPLEX * sizeof(float);
    // 结果: 1 x 1025 (float) - 积累后的结果
    size_t size_result = N_COMPLEX * sizeof(float);

    float* h_input, * h_result_gpu; // Host memory
    float* d_input, * d_power, * d_result; // Device memory
    cufftComplex* d_freq;
    float* d_ones; // 全1向量，用于GEMV求和

    // 使用 Pinned Memory
    CHECK(cudaMallocHost((void**)&h_input, size_input));
    CHECK(cudaMallocHost((void**)&h_result_gpu, size_result));

    CHECK(cudaMalloc(&d_input, size_input));
    CHECK(cudaMalloc(&d_freq, size_freq));
    CHECK(cudaMalloc(&d_power, size_power));
    CHECK(cudaMalloc(&d_result, size_result));
    CHECK(cudaMalloc(&d_ones, N_PULSES * sizeof(float))); // 长度128的全1向量

    // 初始化数据
    // 输入：模拟简单的信号
    for (int i = 0; i < N_PULSES * N_SAMPLES; i++) h_input[i] = 1.0f; // 简单填充

    // 初始化全1向量 (用于求和)
    std::vector<float> h_ones(N_PULSES, 1.0f);
    CHECK(cudaMemcpy(d_ones, h_ones.data(), N_PULSES * sizeof(float), cudaMemcpyHostToDevice));

    // 3. 创建句柄与流
    cudaStream_t streams[N_STREAMS];
    cufftHandle plans[N_STREAMS]; // 每个流一个 Plan (线程安全最佳实践)
    cublasHandle_t cublas_handle;

    CHECK_CUBLAS(cublasCreate(&cublas_handle));

    for (int i = 0; i < N_STREAMS; i++) {
        CHECK(cudaStreamCreate(&streams[i]));
        // R2C Batched Plan: 每个流处理 32 个脉冲
        // 这里的 rank=1, n={2048}, batch=32
        CHECK_CUFFT(cufftPlan1d(&plans[i], N_SAMPLES, CUFFT_R2C, BATCH_PER_STREAM));
        // 绑定流
        CHECK_CUFFT(cufftSetStream(plans[i], streams[i]));
    }

    // 事件用于同步：记录每个流何时完成 Power 计算
    cudaEvent_t stream_done[N_STREAMS];
    for (int i = 0; i < N_STREAMS; i++) CHECK(cudaEventCreate(&stream_done[i]));

    // ============================================================
    // 4. 执行 Pipeline (步骤 1 & 2)
    // ============================================================
    printf("Launching Streams...\n");

    for (int i = 0; i < N_STREAMS; i++) {
        // 计算当前流的偏移量 (索引)
        int pulse_offset = i * BATCH_PER_STREAM;

        // 计算具体的 float 索引 和 complex 索引
        int idx_float = pulse_offset * N_SAMPLES;
        int idx_complex = pulse_offset * N_COMPLEX;

        // --- Step 1.1: H2D ---
        // 直接使用数组取地址，这是你想要的风格！
        CHECK(cudaMemcpyAsync(
            &d_input[idx_float], // 目标
            &h_input[idx_float], // 源头
            BATCH_PER_STREAM * N_SAMPLES * sizeof(float),
            cudaMemcpyHostToDevice,
            streams[i]
        ));

        // --- Step 1.2: FFT (R2C) ---
        CHECK_CUFFT(cufftExecR2C(
            plans[i],
            &d_input[idx_float],   // 输入
            &d_freq[idx_complex]   // 输出
        ));

        // --- Step 2: Power Spectrum (|X|^2) ---
        int total_points = BATCH_PER_STREAM * N_COMPLEX;
        int threads = 256;
        int blocks = (total_points + threads - 1) / threads;

        powerSpectrumKernel << <blocks, threads, 0, streams[i] >> > (
            &d_freq[idx_complex],  // 输入频域数据
            &d_power[idx_complex], // 输出功率数据
            total_points
            );

        // 记录事件
        CHECK(cudaEventRecord(stream_done[i], streams[i]));
    }

    // ============================================================
    // 5. 非相干积累 (步骤 3) - 汇总
    // ============================================================
    // 我们选择 Stream 0 来做最后的汇总
    // 首先，Stream 0 必须等待其他所有流完成
    for (int i = 1; i < N_STREAMS; i++) {
        CHECK(cudaStreamWaitEvent(streams[0], stream_done[i], 0));
    }

    // --- Step 3: Accumulate (GEMV) ---
    // 目标：Sum(Pulse 0..127) for each Range Bin.
    // 矩阵 P (d_power): 128 (Row) x 1025 (Col) [Row-Major]
    // cuBLAS 视角: 1025 (Row) x 128 (Col) [Col-Major]
    // 运算: P_view * Vector_ones (128x1) = Result (1025x1)

    // 参数配置：
    // m = 1025 (cuBLAS 行数 = 物理列数)
    // n = 128  (cuBLAS 列数 = 物理行数)
    // lda = 1025 (物理宽度)

    float alpha = 1.0f;
    float beta = 0.0f;

    // 绑定 cublas 到 Stream 0
    CHECK_CUBLAS(cublasSetStream(cublas_handle, streams[0]));

    CHECK_CUBLAS(cublasSgemv(
        cublas_handle,
        CUBLAS_OP_N,     // 不转置
        N_COMPLEX,       // m: 1025
        N_PULSES,        // n: 128
        &alpha,
        d_power,         // Matrix A
        N_COMPLEX,       // lda: 1025 (物理列宽)
        d_ones,          // Vector x (全1向量)
        1,               // incx
        &beta,
        d_result,        // Vector y (结果)
        1                // incy
    ));

    // --- Step 4: D2H Result ---
    CHECK(cudaMemcpyAsync(h_result_gpu, d_result, size_result, cudaMemcpyDeviceToHost, streams[0]));

    // 同步 Stream 0
    CHECK(cudaStreamSynchronize(streams[0]));
    printf("Processing Complete.\n");

    // ============================================================
    // 6. 验证 (简单检查 DC 分量)
    // ============================================================
    // 输入全是 1.0。
    // R2C FFT 的 DC 分量 (下标0) 应该是 2048 (N)。
    // Power DC 应该是 2048^2 = 4,194,304。
    // 128 个脉冲累加： 128 * 4,194,304 = 536,870,912。

    printf("Verifying DC Component (Index 0)...\n");
    printf("GPU Result: %.2f\n", h_result_gpu[0]);

    float expected = 128.0f * (float)(N_SAMPLES * N_SAMPLES);
    printf("Expected:   %.2f\n", expected);

    if (fabs(h_result_gpu[0] - expected) < 1.0f) {
        printf(">>> TEST PASSED! Accumulation logic is correct.\n");
    }
    else {
        printf(">>> TEST FAILED!\n");
    }

    // 清理
    for (int i = 0; i < N_STREAMS; i++) {
        cudaStreamDestroy(streams[i]);
        cufftDestroy(plans[i]);
        cudaEventDestroy(stream_done[i]);
    }
    cublasDestroy(cublas_handle);
    cudaFreeHost(h_input); cudaFreeHost(h_result_gpu);
    cudaFree(d_input); cudaFree(d_freq); cudaFree(d_power); cudaFree(d_result); cudaFree(d_ones);
}